"""ChromaDB + BM25 hybrid vector store with Reciprocal Rank Fusion (RRF).

Each 3GPP release gets its own ChromaDB collection (rel17, rel19, …).
BM25 index is rebuilt in memory after every upsert — never let it go stale.

Hybrid search (RRF):
  1. ChromaDB cosine search → top n_results * 2 candidates
  2. BM25Okapi search       → top n_results * 2 candidates
  3. RRF: score_i = Σ 1/(60 + rank_j) across both rankings
  4. Return top n_results by descending RRF score

3GPP tokenizer preserves acronyms (UECM, AMF, Nudm) as single tokens.
Splitting on non-alphanumeric chars keeps hyphenated terms but
the tokenizer lowercases everything, so UECM == uecm in BM25.
"""
from __future__ import annotations

import logging
import re

import chromadb
from chromadb import Collection
from rank_bm25 import BM25Okapi

import config
from parsers.chunker import Chunk

logger = logging.getLogger(__name__)

_RELEASE_NUM_RE  = re.compile(r'\d+')
_TOKEN_SPLIT_RE  = re.compile(r'[^a-zA-Z0-9]')

# Module-level BM25 state, keyed by collection name.
# Rebuilt from ChromaDB after every upsert.
_bm25_index:  dict[str, BM25Okapi]   = {}
_bm25_ids:    dict[str, list[str]]   = {}   # collection → chunk_ids (same order as corpus)

_chroma_client: chromadb.PersistentClient | None = None


def _get_client() -> chromadb.PersistentClient:
    global _chroma_client
    if _chroma_client is None:
        _chroma_client = chromadb.PersistentClient(path=config.CHROMA_PATH)
    return _chroma_client


# ── Collection management ─────────────────────────────────────────────────────

def _collection_name(release: str) -> str:
    """'Rel-19' → 'rel19', 'Rel-17' → 'rel17', '' → 'rel_unknown'."""
    m = _RELEASE_NUM_RE.search(release)
    return f"rel{m.group(0)}" if m else "rel_unknown"


def get_collection(release: str) -> Collection:
    """Return or create the ChromaDB collection for *release*.

    Uses cosine similarity (hnsw:space=cosine).
    Collection name encodes the embedding model so a model change
    doesn't silently mix incompatible vectors.
    """
    name   = _collection_name(release)
    client = _get_client()
    col    = client.get_or_create_collection(
        name=name,
        metadata={
            "hnsw:space":      "cosine",
            "embedding_model": config.EMBED_MODEL,
        },
    )
    logger.debug("get_collection: %r (count=%d)", name, col.count())
    return col


# ── Tokenizer ─────────────────────────────────────────────────────────────────

def _tokenize_3gpp(text: str) -> list[str]:
    """Tokenize preserving 3GPP acronyms as single tokens.

    Splits on non-alphanumeric characters so UECM, AMF, Nudm remain whole.
    Result is lowercased. Empty strings are filtered out.
    """
    return [t.lower() for t in _TOKEN_SPLIT_RE.split(text) if t]


# ── BM25 management ───────────────────────────────────────────────────────────

def _rebuild_bm25(collection: Collection) -> None:
    """Load all documents from ChromaDB and rebuild the BM25 index in memory."""
    name  = collection.name
    count = collection.count()
    if count == 0:
        _bm25_index.pop(name, None)
        _bm25_ids.pop(name, None)
        return

    result   = collection.get(include=["documents"])
    ids      = result["ids"]
    docs     = result["documents"] or []
    corpus   = [_tokenize_3gpp(d) for d in docs]

    _bm25_index[name] = BM25Okapi(corpus)
    _bm25_ids[name]   = ids
    logger.debug("_rebuild_bm25: %r — %d docs indexed", name, len(ids))


# ── Upsert ────────────────────────────────────────────────────────────────────

def upsert_chunks(
    collection: Collection,
    chunks_with_embeddings: list[tuple[Chunk, list[float]]],
) -> int:
    """Upsert chunks into ChromaDB, then rebuild BM25 index.

    Returns the number of chunks upserted.
    Idempotent — same chunk_id overwrites existing entry.
    """
    if not chunks_with_embeddings:
        return 0

    ids:        list[str]        = []
    embeddings: list[list[float]] = []
    documents:  list[str]        = []
    metadatas:  list[dict]       = []

    for chunk, vector in chunks_with_embeddings:
        chunk_id = f"{chunk.spec_id}_{chunk.clause_id}_{chunk.chunk_index}"
        ids.append(chunk_id)
        embeddings.append(vector)
        documents.append(chunk.text)
        metadatas.append({
            "spec_id":      chunk.spec_id,
            "release":      chunk.release,
            "clause_id":    chunk.clause_id,
            "clause_title": chunk.clause_title,
            "page":         chunk.page if chunk.page is not None else -1,
            "parent_id":    chunk.parent_id or "",
        })

    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas,
    )
    logger.info(
        "upsert_chunks: %d chunks → collection=%r", len(ids), collection.name
    )

    _rebuild_bm25(collection)
    return len(ids)


# ── Search ────────────────────────────────────────────────────────────────────

def hybrid_search(
    collection: Collection,
    query_embedding: list[float],
    query_text: str,
    n_results: int = config.TOP_K,
) -> list[dict]:
    """BM25 + cosine hybrid search via Reciprocal Rank Fusion.

    Falls back to pure cosine if BM25 index is not available.
    Returns at most n_results results, sorted by descending RRF score.

    Each result dict:
        chunk_id, text, spec_id, release, clause_id, clause_title, page, score
    """
    count = collection.count()
    if count == 0:
        logger.warning("hybrid_search: collection %r is empty", collection.name)
        return []

    effective_n = min(n_results, count)
    candidates  = min(n_results * 2, count)  # over-fetch for fusion

    # ── Step 1: Cosine search ──
    raw = collection.query(
        query_embeddings=[query_embedding],
        n_results=candidates,
        include=["documents", "metadatas", "distances"],
    )
    cosine_ids  = raw["ids"][0]
    cosine_docs = raw["documents"][0]
    cosine_meta = raw["metadatas"][0]

    # Build lookup: id → (doc, meta)
    doc_store: dict[str, tuple[str, dict]] = {
        cid: (doc, meta)
        for cid, doc, meta in zip(cosine_ids, cosine_docs, cosine_meta)
    }

    # ── Step 2: BM25 search (if index available) ──
    name = collection.name
    bm25_ids: list[str] = []

    if name in _bm25_index:
        bm25       = _bm25_index[name]
        all_ids    = _bm25_ids[name]
        qtokens    = _tokenize_3gpp(query_text)
        scores     = bm25.get_scores(qtokens)
        # Pair (id, score), sort descending, take top candidates
        ranked     = sorted(zip(all_ids, scores), key=lambda x: x[1], reverse=True)
        bm25_ids   = [cid for cid, _ in ranked[:candidates]]
        # Add any BM25 hits not in cosine results to doc_store (need to fetch text)
        missing    = [cid for cid in bm25_ids if cid not in doc_store]
        if missing:
            extra = collection.get(ids=missing, include=["documents", "metadatas"])
            for cid, doc, meta in zip(extra["ids"], extra["documents"], extra["metadatas"]):
                doc_store[cid] = (doc, meta)
    else:
        logger.debug("hybrid_search: BM25 index not available for %r, using cosine only", name)
        bm25_ids = cosine_ids[:]

    # ── Step 3: RRF fusion (k=60) ──
    rrf_scores: dict[str, float] = {}
    for rank, cid in enumerate(cosine_ids):
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (60 + rank + 1)
    for rank, cid in enumerate(bm25_ids):
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (60 + rank + 1)

    # ── Step 4: Sort and return top n ──
    ranked_ids = sorted(rrf_scores, key=lambda x: rrf_scores[x], reverse=True)

    results: list[dict] = []
    for cid in ranked_ids[:effective_n]:
        doc, meta = doc_store.get(cid, ("", {}))
        results.append({
            "chunk_id":    cid,
            "text":        doc,
            "score":       round(rrf_scores[cid], 6),
            "spec_id":     meta.get("spec_id", ""),
            "release":     meta.get("release", ""),
            "clause_id":   meta.get("clause_id", ""),
            "clause_title": meta.get("clause_title", ""),
            "page":        meta.get("page", -1),
        })

    logger.info(
        "hybrid_search: %r → %d results (top score=%.4f)",
        collection.name, len(results),
        results[0]["score"] if results else 0.0,
    )
    return results


# ── Graph support helper ──────────────────────────────────────────────────────

def get_all_chroma_meta() -> list[dict]:
    """Return all chunk metadata rows across every ChromaDB collection.

    Used by graph/store.py at startup to build Spec/Clause nodes.
    Returns empty list if the ChromaDB path does not yet exist.
    """
    from pathlib import Path
    if not Path(config.CHROMA_PATH).exists():
        return []
    client = _get_client()
    meta_rows: list[dict] = []
    for col in client.list_collections():
        if col.count() == 0:
            continue
        data = col.get(include=["metadatas"])
        for m in (data["metadatas"] or []):
            meta_rows.append(m)
    logger.debug("get_all_chroma_meta: %d rows across all collections", len(meta_rows))
    return meta_rows


# ── Startup helper ────────────────────────────────────────────────────────────

def rebuild_all_bm25() -> int:
    """Rebuild BM25 index for every existing ChromaDB collection.

    Called at server startup so restarts don't lose the in-memory BM25 state.
    Returns the number of collections rebuilt.
    """
    from pathlib import Path
    if not Path(config.CHROMA_PATH).exists():
        return 0
    client = _get_client()
    cols   = client.list_collections()
    for col in cols:
        _rebuild_bm25(col)
    logger.info("rebuild_all_bm25: %d collections rebuilt", len(cols))
    return len(cols)
