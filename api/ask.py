from __future__ import annotations

import json
import logging
import time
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
            t_start = time.perf_counter()
            route    = classify_query(req.question)
            entities = extract_entities(req.question)
            yield _log(f"Route: {route.value} [{_ts()}]")

            try:
                t_embed = time.perf_counter()
                query_vector = await embed_query(req.question)
                yield _log(f"Query embedded in {time.perf_counter()-t_embed:.3f}s")
            except EmbedError as exc:
                yield {"event": "error", "data": json.dumps({"message": f"embedding failed: {exc}"})}
                yield {"event": "done",  "data": json.dumps({"status": "error"})}
                return

            chroma_chunks: list[dict] = []
            collection = get_collection(req.release)

            # Phase 6: graph entity seeding — prepend direct entity hits before hybrid search
            try:
                from graph.store import get_graph
                from retrieval.graph_retriever import get_graph_seed_chunks
                t_seed = time.perf_counter()
                graph_seeds = get_graph_seed_chunks(req.question, get_graph(), collection)
                if graph_seeds:
                    chroma_chunks.extend(graph_seeds)
                    yield _log(
                        f"Graph entity seeds: {len(graph_seeds)} chunks in "
                        f"{time.perf_counter()-t_seed:.3f}s"
                    )
            except Exception as exc:
                logger.debug("Graph entity seeding skipped: %s", exc)

            if route in (QueryRoute.CHROMA, QueryRoute.BOTH):
                t_search = time.perf_counter()
                hybrid_results = hybrid_search(collection, query_vector, req.question)
                top_score = hybrid_results[0]["score"] if hybrid_results else 0.0
                yield _log(
                    f"Hybrid search: {len(hybrid_results)} chunks, "
                    f"top RRF={top_score:.4f}, took {time.perf_counter()-t_search:.3f}s"
                )
                # Merge hybrid results (avoid duplicating graph seeds)
                seed_ids = {c.get("chunk_id") for c in chroma_chunks}
                for c in hybrid_results:
                    if c.get("chunk_id") not in seed_ids:
                        chroma_chunks.append(c)

            # Phase 4: graph expansion
            if chroma_chunks:
                try:
                    from graph.store import get_graph
                    from retrieval.graph_retriever import expand_with_graph
                    t_expand = time.perf_counter()
                    G = get_graph()
                    chroma_chunks, provenance = expand_with_graph(
                        chroma_chunks, req.question, G, collection
                    )
                    neighbor_count = sum(1 for c in chroma_chunks if c.get("graph_distance", 0) > 0)
                    yield _log(
                        f"Graph expansion: +{neighbor_count} neighbour chunks in "
                        f"{time.perf_counter()-t_expand:.3f}s"
                    )
                    # Graph neighbourhood debug summary
                    _log_graph_neighbourhood(G, chroma_chunks, provenance, req.question)
                except Exception as exc:
                    logger.debug("Graph expansion skipped: %s", exc)

            structured_text: str | None = None
            if route in (QueryRoute.POSTGRES, QueryRoute.BOTH):
                t_struct = time.perf_counter()
                structured_text = await _fetch_structured(entities, req.question, db)
                if structured_text:
                    yield _log(
                        f"Structured context: {len(structured_text)} chars in "
                        f"{time.perf_counter()-t_struct:.3f}s"
                    )

            ctx_preview, used_preview = assemble_context(chroma_chunks, structured_text)
            ctx_tokens = count_tokens(ctx_preview)
            yield _log(
                f"Context assembled: {ctx_tokens}/{config.MAX_CONTEXT_TOKENS} tokens, "
                f"{len(used_preview)} chunks, total {time.perf_counter()-t_start:.3f}s"
            )
            yield _log("Streaming from LLM...")

            sources = [
                {"spec_id": c["spec_id"], "clause_id": c["clause_id"]}
                for c in chroma_chunks
            ]
            yield {"event": "sources", "data": json.dumps(sources)}

            t_first_token: float | None = None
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
                    if t_first_token is None:
                        t_first_token = time.perf_counter()
                        logger.info(
                            "[ask] %s first token received — TTFT %.3fs",
                            _ts(), t_first_token - t_start,
                        )
                    yield {"event": "token", "data": item_type}

            t_done = time.perf_counter()
            logger.info(
                "[ask] %s streaming complete — total %.3fs",
                _ts(), t_done - t_start,
            )
            yield {"event": "done", "data": json.dumps({"status": "complete"})}

        except Exception as exc:
            logger.exception("event_generator: %s", exc)
            yield {"event": "error", "data": json.dumps({"message": "internal error"})}
            yield {"event": "done",  "data": json.dumps({"status": "error"})}

    return EventSourceResponse(event_generator())


def _log_graph_neighbourhood(G, chunks: list[dict], provenance: list[dict], question: str) -> None:
    """Log a compact graph neighbourhood summary for the current query at DEBUG level."""
    seed_clauses   = [(c["spec_id"], c["clause_id"]) for c in chunks if c.get("graph_distance", 0) == 0]
    nbr_clauses    = [(c["spec_id"], c["clause_id"], c.get("graph_rel", "?")) for c in chunks if c.get("graph_distance", 0) > 0]
    logger.debug(
        "[graph-neighbourhood] question=%r | graph nodes=%d edges=%d | "
        "seeds=%s | neighbours=%s | provenance_edges=%d",
        question[:60],
        G.number_of_nodes(),
        G.number_of_edges(),
        seed_clauses,
        nbr_clauses,
        len(provenance),
    )
    for edge in provenance:
        logger.debug(
            "[graph-neighbourhood]   %s -[%s]-> %s",
            edge.get("from_node", "?"),
            edge.get("rel", "?"),
            edge.get("to_node", "?"),
        )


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
