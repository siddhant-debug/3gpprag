"""Local sentence-transformers embedding client.

Uses all-mpnet-base-v2 (768-dim) by default — no API key, no rate limits.
Model is lazy-loaded on first call and cached for the process lifetime.
Encoding runs in a thread-pool executor to keep the async event loop free.
"""
from __future__ import annotations

import asyncio
import logging

import config
from parsers.chunker import Chunk

logger = logging.getLogger(__name__)

_model = None  # lazy-loaded SentenceTransformer instance


class EmbedError(Exception):
    """Raised on model load failure or dimension mismatch."""


def _get_model():
    global _model
    if _model is None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise EmbedError(
                "sentence-transformers not installed. Run: pip install sentence-transformers"
            ) from exc
        logger.info("Loading embedding model: %s (first call — may take a moment)", config.EMBED_MODEL)
        _model = SentenceTransformer(config.EMBED_MODEL)
        logger.info("Embedding model loaded (dim=%d)", config.EMBED_DIM)
    return _model


def _encode_sync(texts: list[str]) -> list[list[float]]:
    """Blocking encode — called via run_in_executor."""
    model = _get_model()
    vectors = model.encode(
        texts,
        batch_size=config.EMBED_BATCH_SIZE,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    return vectors.tolist()


# ── Public API ────────────────────────────────────────────────────────────────

async def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a list of strings. Returns vectors in the same order as input."""
    if not texts:
        return []
    loop = asyncio.get_event_loop()
    vectors: list[list[float]] = await loop.run_in_executor(None, _encode_sync, texts)

    if vectors and len(vectors[0]) != config.EMBED_DIM:
        raise EmbedError(
            f"Embedding dimension mismatch: expected {config.EMBED_DIM}, "
            f"got {len(vectors[0])}. Check EMBED_MODEL in config."
        )

    logger.info(
        "embed_texts: %d texts → %d vectors (dim=%d)",
        len(texts), len(vectors),
        len(vectors[0]) if vectors else 0,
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
