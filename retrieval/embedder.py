"""Ollama embedding client using nomic-embed-text (768-dim).

Calls the local Ollama /api/embed endpoint — no Python model load, no warmup delay.
Ollama must be running on OLLAMA_BASE_URL before the server starts.
"""
from __future__ import annotations

import logging

import httpx

import config
from parsers.chunker import Chunk

logger = logging.getLogger(__name__)


class EmbedError(Exception):
    """Raised on Ollama connection failure or dimension mismatch."""


async def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a list of strings via Ollama /api/embed. Returns vectors in input order."""
    if not texts:
        return []

    url = f"{config.OLLAMA_BASE_URL}/api/embed"
    payload = {"model": config.EMBED_MODEL, "input": texts}

    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
    except httpx.HTTPError as exc:
        raise EmbedError(f"Ollama embedding request failed: {exc}") from exc

    data = resp.json()
    vectors: list[list[float]] = data.get("embeddings", [])

    if not vectors:
        raise EmbedError(f"Ollama returned no embeddings. Response: {data}")

    if len(vectors[0]) != config.EMBED_DIM:
        raise EmbedError(
            f"Embedding dimension mismatch: expected {config.EMBED_DIM}, "
            f"got {len(vectors[0])}. Check EMBED_MODEL / EMBED_DIM in config."
        )

    logger.info(
        "embed_texts: %d texts → %d vectors (dim=%d)",
        len(texts), len(vectors), len(vectors[0]),
    )
    return vectors


async def embed_query(query: str) -> list[float]:
    """Embed a single query string."""
    vectors = await embed_texts([query])
    return vectors[0]


async def embed_chunks(chunks: list[Chunk]) -> list[tuple[Chunk, list[float]]]:
    """Format each chunk as 'Clause {id}: {title}\\n\\n{text}', then embed."""
    if not chunks:
        return []
    texts = [
        f"Clause {c.clause_id}: {c.clause_title}\n\n{c.text}"
        for c in chunks
    ]
    vectors = await embed_texts(texts)
    return list(zip(chunks, vectors))
