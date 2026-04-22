from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import AsyncGenerator

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse
from sqlalchemy.ext.asyncio import AsyncSession

import config
from db.base import get_db
from generation.assembler import assemble_context, count_tokens
from generation.llm import stream_with_retry
from retrieval.classifier import QueryRoute, classify_query, extract_entities
from retrieval.embedder import EmbedError, embed_query
from retrieval.structured_store import (
    find_api_by_spec,
    find_data_type,
    find_endpoints,
    find_mandatory_fields,
    format_datatype_for_context,
    format_endpoints_for_context,
    format_mandatory_for_context,
)
from retrieval.vector_store import get_collection, hybrid_search

logger = logging.getLogger(__name__)

router = APIRouter(tags=["ask"])


def _ts() -> str:
    return datetime.now().strftime("%H:%M:%S.%f")[:-3]


def _log(msg: str) -> dict:
    return {"event": "log", "data": json.dumps({"ts": _ts(), "msg": msg})}


class AskRequest(BaseModel):
    question: str
    release: str = "Rel-19"


@router.post("/ask/stream")
async def ask_stream(req: AskRequest, db: AsyncSession = Depends(get_db)):
    async def event_generator() -> AsyncGenerator[dict, None]:
        try:
            route    = classify_query(req.question)
            entities = extract_entities(req.question)
            yield _log(f"Route: {route.value}")

            try:
                query_vector = await embed_query(req.question)
            except EmbedError as exc:
                yield {"event": "error", "data": json.dumps({"message": f"embedding failed: {exc}"})}
                yield {"event": "done",  "data": json.dumps({"status": "error"})}
                return
            yield _log("Query embedded")

            chroma_chunks: list[dict] = []
            if route in (QueryRoute.CHROMA, QueryRoute.BOTH):
                collection    = get_collection(req.release)
                chroma_chunks = hybrid_search(collection, query_vector, req.question)
                top_score = chroma_chunks[0]["score"] if chroma_chunks else 0.0
                yield _log(f"Found {len(chroma_chunks)} chunks (top RRF score: {top_score:.4f})")

            structured_text: str | None = None
            if route in (QueryRoute.POSTGRES, QueryRoute.BOTH):
                structured_text = await _fetch_structured(entities, req.question, db)
                if structured_text:
                    yield _log(f"Structured context: {len(structured_text)} chars")

            ctx_preview, used_preview = assemble_context(chroma_chunks, structured_text)
            ctx_tokens = count_tokens(ctx_preview)
            yield _log(f"Context: {ctx_tokens}/{config.MAX_CONTEXT_TOKENS} tokens, {len(used_preview)} chunks included")
            yield _log("Streaming from LLM...")

            sources = [
                {"spec_id": c["spec_id"], "clause_id": c["clause_id"]}
                for c in chroma_chunks
            ]
            yield {"event": "sources", "data": json.dumps(sources)}

            async for item_type, _payload in stream_with_retry(
                chroma_chunks, structured_text, req.question
            ):
                if item_type == "__sources__":
                    pass  # already emitted above; retry re-emits are ignored
                elif item_type == "__error__":
                    yield {"event": "error", "data": json.dumps({"message": "LLM error"})}
                elif item_type == "__done__":
                    break
                else:
                    yield {"event": "token", "data": item_type}

            yield {"event": "done", "data": json.dumps({"status": "complete"})}

        except Exception as exc:
            logger.exception("event_generator: %s", exc)
            yield {"event": "error", "data": json.dumps({"message": "internal error"})}
            yield {"event": "done",  "data": json.dumps({"status": "error"})}

    return EventSourceResponse(event_generator())


async def _fetch_structured(
    entities: dict[str, str | None],
    question: str,
    db: AsyncSession,
) -> str | None:
    parts: list[str] = []
    question_lower = question.lower()
    api_hit = False

    if entities.get("api_name"):
        eps = await find_endpoints(api_name=entities["api_name"], session=db)
        if eps:
            parts.append(format_endpoints_for_context(eps))
            api_hit = True

    if entities.get("data_type"):
        if "mandatory" in question_lower or "required" in question_lower:
            fields = await find_mandatory_fields(entities["data_type"], db)
            parts.append(format_mandatory_for_context(fields, entities["data_type"]))
        else:
            dt = await find_data_type(entities["data_type"], db)
            if dt:
                parts.append(format_datatype_for_context(dt))

    if entities.get("spec_id") and not api_hit:
        api = await find_api_by_spec(entities["spec_id"], db)
        if api:
            eps = await find_endpoints(api_name=api["api_name"], session=db)
            if eps:
                parts.append(format_endpoints_for_context(eps))

    return "\n\n".join(parts) if parts else None
