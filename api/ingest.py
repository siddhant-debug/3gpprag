from __future__ import annotations

import json
import logging
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import AsyncGenerator

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse
from sqlalchemy.ext.asyncio import AsyncSession

import config
from db.base import get_db
from graph.graph_builder import add_clause_graph, add_citation_graph, add_entity_graph
from parsers.chunker import chunk_clauses
from parsers.docx_parser import parse_docx
from parsers.yaml_parser import parse_yaml, ParsedYaml
from parsers.zip_handler import extract_and_route
from retrieval.embedder import EmbedError, embed_chunks, embed_texts
from retrieval.structured_store import persist_cross_refs, persist_yaml, resolve_cross_refs
from retrieval.vector_store import get_collection, upsert_chunks

logger = logging.getLogger(__name__)

router = APIRouter(tags=["ingest"])


def _ts() -> str:
    return datetime.now().strftime("%H:%M:%S.%f")[:-3]


def _log(msg: str, level: str = "INFO") -> dict:
    return {"event": "log", "data": json.dumps({"ts": _ts(), "level": level, "msg": msg})}


class IngestResponse(BaseModel):
    filename: str
    files_processed: list[str]
    chunks_created: int
    endpoints_stored: int
    data_types_stored: int
    cross_refs_stored: int
    files_skipped: list[str]
    duration_seconds: float


def _update_graph_docx(spec_id: str, release: str, clauses, cross_refs: list[dict]) -> None:
    """Add clause + citation nodes to the live graph after a DOCX ingest."""
    try:
        from graph.store import get_graph
        g = get_graph()
        add_clause_graph(g, spec_id, release, clauses)
        add_citation_graph(g, cross_refs)
    except Exception as exc:
        logger.warning("_update_graph_docx: %s", exc)


def _update_graph_yaml(parsed, spec_id: str, release: str) -> None:
    """Add entity nodes to the live graph after a YAML ingest."""
    try:
        from graph.store import get_graph
        g = get_graph()
        add_entity_graph(g, parsed, spec_id, release)
    except Exception as exc:
        logger.warning("_update_graph_yaml: %s", exc)


def _check_already_ingested(spec_id: str, release: str) -> bool:
    """Return True if any chunks for this spec_id+release already exist in ChromaDB."""
    collection = get_collection(release)
    result = collection.get(where={"spec_id": spec_id}, limit=1, include=[])
    return len(result["ids"]) > 0


@router.post("/ingest", response_model=IngestResponse)
async def ingest(
    file: UploadFile = File(...),
    spec_id: str = Form(""),
    release: str = Form("Rel-19"),
    version: str = Form(""),
    force: bool = Form(False),
    db: AsyncSession = Depends(get_db),
) -> IngestResponse:
    t0 = time.perf_counter()
    file_bytes = await file.read()
    filename = file.filename or ""
    ext = Path(filename).suffix.lower()

    if ext == ".docx":
        result = await _ingest_docx_bytes(file_bytes, filename, spec_id, release, version, force, db)
    elif ext in (".yaml", ".yml"):
        result = await _ingest_yaml_bytes(file_bytes, filename, release, db)
    elif ext == ".zip":
        result = await _ingest_zip_bytes(file_bytes, filename, release, force, db)
    else:
        raise HTTPException(status_code=415, detail=f"Unsupported file type: {ext!r}")

    return IngestResponse(
        filename=filename,
        duration_seconds=round(time.perf_counter() - t0, 2),
        **result,
    )


# ── Internal helpers ──────────────────────────────────────────────────────────

async def _ingest_docx_bytes(
    file_bytes: bytes,
    filename: str,
    spec_id: str,
    release: str,
    version: str,
    force: bool,
    db: AsyncSession,
) -> dict:
    if not spec_id.strip():
        raise HTTPException(status_code=422, detail="spec_id is required for DOCX files")

    if _check_already_ingested(spec_id, release):
        if not force:
            logger.info("_ingest_docx_bytes: %s/%s already ingested, skipping (use force=true to re-ingest)", spec_id, release)
            return {
                "files_processed": [],
                "chunks_created": 0,
                "endpoints_stored": 0,
                "data_types_stored": 0,
                "cross_refs_stored": 0,
                "files_skipped": [f"{filename} (already ingested — pass force=true to re-ingest)"],
            }
        logger.warning("_ingest_docx_bytes: force re-ingesting %s/%s", spec_id, release)

    tmp = tempfile.NamedTemporaryFile(suffix=".docx", delete=False)
    try:
        tmp.write(file_bytes)
        tmp.flush()
        tmp.close()

        clauses = parse_docx(tmp.name, spec_id, release, version)
        cross_refs = [ref for c in clauses for ref in c.cross_refs]

        chunks = chunk_clauses(clauses)

        bad = [c for c in chunks if not c.spec_id or not c.clause_id]
        if bad:
            raise HTTPException(
                status_code=422,
                detail=f"{len(bad)} chunk(s) have empty spec_id or clause_id",
            )

        try:
            chunks_with_embeddings = await embed_chunks(chunks)
        except EmbedError as exc:
            raise HTTPException(status_code=503, detail=f"Embedding failed: {exc}") from exc

        collection = get_collection(release)
        n_chunks = upsert_chunks(collection, chunks_with_embeddings)

        n_refs = 0
        try:
            n_refs = await persist_cross_refs(cross_refs, db)
        except Exception:
            logger.warning("_ingest_docx_bytes: cross_ref persistence failed, continuing")

        _update_graph_docx(spec_id, release, clauses, cross_refs)

        try:
            await resolve_cross_refs(db)
        except Exception:
            logger.warning("_ingest_docx_bytes: resolve_cross_refs failed, continuing")

    finally:
        Path(tmp.name).unlink(missing_ok=True)

    return {
        "files_processed": [filename],
        "chunks_created": n_chunks,
        "endpoints_stored": 0,
        "data_types_stored": 0,
        "cross_refs_stored": n_refs,
        "files_skipped": [],
    }


async def _ingest_yaml_bytes(
    file_bytes: bytes,
    filename: str,
    release: str,
    db: AsyncSession,
) -> dict:
    tmp = tempfile.NamedTemporaryFile(suffix=".yaml", delete=False)
    try:
        tmp.write(file_bytes)
        tmp.flush()
        tmp.close()

        parsed: ParsedYaml = parse_yaml(tmp.name, release, hint_filename=filename)
        counts = await persist_yaml(parsed, db)
        _update_graph_yaml(parsed, parsed.spec_id, release)
        try:
            await resolve_cross_refs(db)
        except Exception:
            logger.warning("_ingest_yaml_bytes: resolve_cross_refs failed, continuing")
    finally:
        Path(tmp.name).unlink(missing_ok=True)

    return {
        "files_processed": [filename],
        "chunks_created": 0,
        "endpoints_stored": counts.get("endpoints", 0),
        "data_types_stored": counts.get("data_types", 0),
        "cross_refs_stored": 0,
        "files_skipped": [],
    }


async def _ingest_zip_bytes(
    file_bytes: bytes,
    filename: str,
    release: str,
    force: bool,
    db: AsyncSession,
) -> dict:
    clauses, yamls, skipped = extract_and_route(file_bytes, release)

    n_chunks = 0
    n_endpoints = 0
    n_data_types = 0
    n_refs = 0
    files_processed: list[str] = []

    if clauses:
        # Filter out already-ingested specs unless force=True
        if not force:
            spec_ids_in_zip = list({c.spec_id for c in clauses})
            already_done = [sid for sid in spec_ids_in_zip if _check_already_ingested(sid, release)]
            if already_done:
                skipped.extend([f"{sid} (already ingested — pass force=true to re-ingest)" for sid in already_done])
                clauses = [c for c in clauses if c.spec_id not in already_done]
                logger.info("_ingest_zip_bytes: skipping already-ingested specs: %s", already_done)

    if clauses:
        chunks = chunk_clauses(clauses)
        bad = [c for c in chunks if not c.spec_id or not c.clause_id]
        if bad:
            raise HTTPException(
                status_code=422,
                detail=f"{len(bad)} chunk(s) from ZIP have empty spec_id or clause_id",
            )
        try:
            chunks_with_embeddings = await embed_chunks(chunks)
        except EmbedError as exc:
            raise HTTPException(status_code=503, detail=f"Embedding failed: {exc}") from exc

        collection = get_collection(release)
        n_chunks = upsert_chunks(collection, chunks_with_embeddings)

        cross_refs = [ref for c in clauses for ref in c.cross_refs]
        try:
            n_refs = await persist_cross_refs(cross_refs, db)
        except Exception:
            logger.warning("_ingest_zip_bytes: cross_ref persistence failed, continuing")

        # Group clauses back by spec_id for per-spec graph update
        by_spec: dict[str, list] = {}
        for c in clauses:
            by_spec.setdefault(c.spec_id, []).append(c)
        for sid, spec_clauses in by_spec.items():
            spec_cross_refs = [ref for c in spec_clauses for ref in c.cross_refs]
            _update_graph_docx(sid, release, spec_clauses, spec_cross_refs)

        spec_ids = list({c.spec_id for c in clauses})
        files_processed.extend(spec_ids)

    for parsed in yamls:
        counts = await persist_yaml(parsed, db)
        n_endpoints += counts.get("endpoints", 0)
        n_data_types += counts.get("data_types", 0)
        files_processed.append(parsed.api_name)
        _update_graph_yaml(parsed, parsed.spec_id, release)

    try:
        await resolve_cross_refs(db)
    except Exception:
        logger.warning("_ingest_zip_bytes: resolve_cross_refs failed, continuing")

    return {
        "files_processed": files_processed,
        "chunks_created": n_chunks,
        "endpoints_stored": n_endpoints,
        "data_types_stored": n_data_types,
        "cross_refs_stored": n_refs,
        "files_skipped": skipped,
    }


# ── Streaming ingest ──────────────────────────────────────────────────────────

@router.post("/ingest/stream")
async def ingest_stream(
    file: UploadFile = File(...),
    spec_id: str = Form(""),
    release: str = Form("Rel-19"),
    version: str = Form(""),
    force: bool = Form(False),
    db: AsyncSession = Depends(get_db),
):
    file_bytes = await file.read()
    filename = file.filename or ""

    async def generator() -> AsyncGenerator[dict, None]:
        t0 = time.perf_counter()
        try:
            ext = Path(filename).suffix.lower()
            if ext not in (".docx", ".yaml", ".yml", ".zip"):
                yield _log(f"Unsupported file type: {ext!r}", "ERROR")
                yield {"event": "done", "data": json.dumps({"chunks_created": 0, "endpoints_stored": 0, "duration_seconds": 0})}
                return

            yield _log(f"Received: {filename}")

            if ext == ".docx":
                async for event in _stream_docx(file_bytes, filename, spec_id, release, version, force, db):
                    yield event
            elif ext in (".yaml", ".yml"):
                async for event in _stream_yaml(file_bytes, filename, release, db):
                    yield event
            elif ext == ".zip":
                async for event in _stream_zip(file_bytes, filename, release, force, db):
                    yield event
            # Sub-generators emit their own `done` event; no outer done needed here.

        except Exception as exc:
            logger.exception("ingest_stream generator: %s", exc)
            yield _log(f"Unexpected error: {exc}", "ERROR")
            yield {"event": "done", "data": json.dumps({"chunks_created": 0, "endpoints_stored": 0, "duration_seconds": round(time.perf_counter() - t0, 2)})}

    return EventSourceResponse(generator())


async def _stream_docx(
    file_bytes: bytes,
    filename: str,
    spec_id: str,
    release: str,
    version: str,
    force: bool,
    db: AsyncSession,
) -> AsyncGenerator[dict, None]:
    t0 = time.perf_counter()
    n_chunks = 0
    tmp_path: Path | None = None
    try:
        if not spec_id.strip():
            yield _log("spec_id is required for DOCX files", "ERROR")
            return

        if _check_already_ingested(spec_id, release):
            if not force:
                yield _log(f"{filename} already ingested — pass force=true to re-ingest", "WARNING")
                return
            yield _log(f"Force re-ingesting {spec_id}/{release}", "WARNING")

        tmp = tempfile.NamedTemporaryFile(suffix=".docx", delete=False)
        tmp_path = Path(tmp.name)
        tmp.write(file_bytes)
        tmp.flush()
        tmp.close()

        yield _log(f"Parsing DOCX: {filename}")
        clauses = parse_docx(tmp.name, spec_id, release, version)
        cross_refs = [ref for c in clauses for ref in c.cross_refs]
        yield _log(f"Parsed {len(clauses)} clauses")

        chunks = chunk_clauses(clauses)
        yield _log(f"Chunked into {len(chunks)} pieces (≤{config.MAX_CHUNK_TOKENS} tokens each)")

        bad = [c for c in chunks if not c.spec_id or not c.clause_id]
        if bad:
            yield _log(f"{len(bad)} chunk(s) have empty spec_id or clause_id", "ERROR")
            return

        batch_size = config.EMBED_BATCH_SIZE
        n_batches = max(1, (len(chunks) + batch_size - 1) // batch_size)
        chunks_with_emb: list[tuple] = []

        for batch_num, start in enumerate(range(0, len(chunks), batch_size), 1):
            batch = chunks[start:start + batch_size]
            texts = [f"Clause {c.clause_id}: {c.clause_title}\n\n{c.text}" for c in batch]
            yield _log(f"Embedding {len(chunks)} chunks (batch {batch_num}/{n_batches})...")
            vectors = await embed_texts(texts)
            chunks_with_emb.extend(zip(batch, vectors))

        collection = get_collection(release)
        n_chunks = upsert_chunks(collection, chunks_with_emb)
        yield _log(f"Stored {n_chunks} vectors in ChromaDB ({release})")

        try:
            n_refs = await persist_cross_refs(cross_refs, db)
            yield _log(f"Stored {n_refs} cross-references")
        except Exception:
            yield _log("Cross-reference persistence failed (continuing)", "WARNING")

        _update_graph_docx(spec_id, release, clauses, cross_refs)
        yield _log("Knowledge graph updated")

    except Exception as exc:
        yield _log(f"DOCX ingest failed: {exc}", "ERROR")
    finally:
        if tmp_path:
            tmp_path.unlink(missing_ok=True)
        yield {"event": "done", "data": json.dumps({
            "chunks_created": n_chunks,
            "endpoints_stored": 0,
            "duration_seconds": round(time.perf_counter() - t0, 2),
        })}


async def _stream_yaml(
    file_bytes: bytes,
    filename: str,
    release: str,
    db: AsyncSession,
) -> AsyncGenerator[dict, None]:
    t0 = time.perf_counter()
    n_endpoints = 0
    tmp_path: Path | None = None
    try:
        tmp = tempfile.NamedTemporaryFile(suffix=".yaml", delete=False)
        tmp_path = Path(tmp.name)
        tmp.write(file_bytes)
        tmp.flush()
        tmp.close()

        yield _log(f"Parsing YAML: {filename}")
        parsed = parse_yaml(tmp.name, release, hint_filename=filename)
        yield _log(f"Parsed API: {parsed.api_name}")

        counts = await persist_yaml(parsed, db)
        n_endpoints = counts.get("endpoints", 0)
        yield _log(f"Stored {n_endpoints} endpoints, {counts.get('data_types', 0)} data types")
        _update_graph_yaml(parsed, parsed.spec_id, release)
        yield _log("Knowledge graph updated")

    except Exception as exc:
        yield _log(f"YAML ingest failed: {exc}", "ERROR")
    finally:
        if tmp_path:
            tmp_path.unlink(missing_ok=True)
        yield {"event": "done", "data": json.dumps({
            "chunks_created": 0,
            "endpoints_stored": n_endpoints,
            "duration_seconds": round(time.perf_counter() - t0, 2),
        })}


async def _stream_zip(
    file_bytes: bytes,
    filename: str,
    release: str,
    force: bool,
    db: AsyncSession,
) -> AsyncGenerator[dict, None]:
    t0 = time.perf_counter()
    total_chunks = 0
    total_endpoints = 0
    try:
        yield _log(f"Extracting ZIP: {filename}")
        clauses, yamls, skipped = extract_and_route(file_bytes, release)
        yield _log(f"Found {len({c.spec_id for c in clauses})} DOCX spec(s), {len(yamls)} YAML(s) in ZIP")

        for s in skipped:
            yield _log(f"Skipped: {s}", "WARNING")

        if clauses and not force:
            spec_ids_in_zip = list({c.spec_id for c in clauses})
            already_done = [sid for sid in spec_ids_in_zip if _check_already_ingested(sid, release)]
            if already_done:
                for sid in already_done:
                    yield _log(f"{sid} already ingested — skipping (use force=true to re-ingest)", "WARNING")
                clauses = [c for c in clauses if c.spec_id not in already_done]

        if clauses:
            by_spec: dict[str, list] = {}
            for c in clauses:
                by_spec.setdefault(c.spec_id, []).append(c)

            batch_size = config.EMBED_BATCH_SIZE

            for sid, spec_clauses in by_spec.items():
                yield _log(f"Processing {sid}: {len(spec_clauses)} clauses")
                chunks = chunk_clauses(spec_clauses)
                yield _log(f"Chunked {sid} into {len(chunks)} pieces")

                bad = [c for c in chunks if not c.spec_id or not c.clause_id]
                if bad:
                    yield _log(f"{sid}: {len(bad)} chunk(s) with empty spec_id/clause_id — skipping", "ERROR")
                    continue

                n_batches = max(1, (len(chunks) + batch_size - 1) // batch_size)
                chunks_with_emb: list[tuple] = []
                embed_ok = True

                for batch_num, start in enumerate(range(0, len(chunks), batch_size), 1):
                    batch = chunks[start:start + batch_size]
                    texts = [f"Clause {c.clause_id}: {c.clause_title}\n\n{c.text}" for c in batch]
                    yield _log(f"{sid}: embedding batch {batch_num}/{n_batches}...")
                    try:
                        vectors = await embed_texts(texts)
                    except Exception as exc:
                        yield _log(f"{sid}: embedding failed: {exc}", "ERROR")
                        embed_ok = False
                        break
                    chunks_with_emb.extend(zip(batch, vectors))

                if not embed_ok:
                    continue

                collection = get_collection(release)
                n = upsert_chunks(collection, chunks_with_emb)
                total_chunks += n
                yield _log(f"{sid}: stored {n} vectors in ChromaDB ({release})")

                cross_refs = [ref for c in spec_clauses for ref in c.cross_refs]
                try:
                    await persist_cross_refs(cross_refs, db)
                except Exception:
                    yield _log(f"{sid}: cross-reference persistence failed (continuing)", "WARNING")
                _update_graph_docx(sid, release, spec_clauses, cross_refs)
                yield _log(f"{sid}: knowledge graph updated")

        for parsed in yamls:
            yield _log(f"Storing YAML API: {parsed.api_name}")
            counts = await persist_yaml(parsed, db)
            ep = counts.get("endpoints", 0)
            total_endpoints += ep
            yield _log(f"{parsed.api_name}: {ep} endpoints, {counts.get('data_types', 0)} data types stored")
            _update_graph_yaml(parsed, parsed.spec_id, release)
            yield _log(f"{parsed.api_name}: knowledge graph updated")

    except Exception as exc:
        yield _log(f"ZIP ingest failed: {exc}", "ERROR")
    finally:
        yield {"event": "done", "data": json.dumps({
            "chunks_created": total_chunks,
            "endpoints_stored": total_endpoints,
            "duration_seconds": round(time.perf_counter() - t0, 2),
        })}
