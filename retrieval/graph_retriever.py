"""Graph-enhanced retrieval: expand seed chunks via the knowledge graph.

Three expansion strategies applied in order:
  1. Hierarchy   — fetch parent clause chunks (HAS_PARENT traversal)
  2. Citation    — fetch 1-hop CITES targets from seed clause nodes
  3. Entity      — resolve api_name/data_type entities → their defining clause chunks

Each expanded chunk gains two extra keys:
  graph_distance: int   — 0 = seed, 1 = first-hop neighbour
  graph_rel:      str   — e.g. "HAS_PARENT", "CITES", "DESCRIBED_IN"

All timing is logged with timestamps for performance visibility.
"""
from __future__ import annotations

import logging
import time
from datetime import datetime
from typing import TYPE_CHECKING

import networkx as nx

if TYPE_CHECKING:
    from chromadb import Collection

logger = logging.getLogger(__name__)


def _ts() -> str:
    return datetime.now().strftime("%H:%M:%S.%f")[:-3]


# ── Public API ────────────────────────────────────────────────────────────────

def expand_with_graph(
    seed_chunks: list[dict],
    question: str,
    graph: nx.MultiDiGraph,
    collection: "Collection",
    max_hops: int = 1,
) -> tuple[list[dict], list[dict]]:
    """Expand seed chunks using graph traversal.

    Args:
        seed_chunks:  Results from hybrid_search (each has spec_id, clause_id, text, …).
        question:     Original user question (used for entity extraction).
        graph:        Live knowledge graph from graph.store.get_graph().
        collection:   ChromaDB collection for the current release.
        max_hops:     Maximum graph hops (default 1).

    Returns:
        (all_chunks, provenance_edges)
        all_chunks:       seed_chunks + expanded neighbours, deduplicated by chunk_id.
                          Seed chunks carry graph_distance=0; neighbours carry distance=1.
        provenance_edges: list of {from_node, to_node, rel} used during expansion.
    """
    t0 = time.perf_counter()

    # Mark seeds with distance=0
    seen_chunk_ids: set[str] = set()
    result_chunks: list[dict] = []
    for chunk in seed_chunks:
        chunk_copy = dict(chunk)
        chunk_copy.setdefault("graph_distance", 0)
        chunk_copy.setdefault("graph_rel", "seed")
        cid = chunk_copy.get("chunk_id", "")
        if cid not in seen_chunk_ids:
            seen_chunk_ids.add(cid)
            result_chunks.append(chunk_copy)

    provenance: list[dict] = []

    if max_hops < 1 or graph.number_of_nodes() == 0:
        return result_chunks, provenance

    # Collect unique (spec_id, clause_id) pairs from seeds
    seed_clause_keys: list[tuple[str, str]] = list({
        (c["spec_id"], c["clause_id"])
        for c in seed_chunks
        if c.get("spec_id") and c.get("clause_id")
    })

    # ── 1. Hierarchy expansion ────────────────────────────────────────────────
    h_targets: list[tuple[str, str, str]] = []  # (spec_id, clause_id, rel)
    for spec_id, clause_id in seed_clause_keys:
        clause_node = f"clause:{spec_id}:{clause_id}"
        if not graph.has_node(clause_node):
            continue
        for _, neighbor, data in graph.out_edges(clause_node, data=True):
            if data.get("rel") == "HAS_PARENT":
                nb_data = graph.nodes[neighbor]
                if nb_data.get("type") == "clause":
                    h_targets.append((nb_data["spec_id"], nb_data["clause_id"], "HAS_PARENT"))
                    provenance.append({"from_node": clause_node, "to_node": neighbor, "rel": "HAS_PARENT"})

    if h_targets:
        expanded = _fetch_clause_chunks(collection, h_targets, seen_chunk_ids, "HAS_PARENT")
        result_chunks.extend(expanded)
        logger.debug("[graph_retriever] hierarchy expansion: +%d chunks", len(expanded))

    # ── 1b. Sibling expansion ─────────────────────────────────────────────────
    s_targets: list[tuple[str, str, str]] = []
    for spec_id, clause_id in seed_clause_keys:
        clause_node = f"clause:{spec_id}:{clause_id}"
        if not graph.has_node(clause_node):
            continue
        sib_count = 0
        for _, sibling_node, data in graph.out_edges(clause_node, data=True):
            if data.get("rel") != "HAS_SIBLING":
                continue
            nb_data = graph.nodes[sibling_node]
            if nb_data.get("type") == "clause":
                s_targets.append((nb_data["spec_id"], nb_data["clause_id"], "HAS_SIBLING"))
                provenance.append({"from_node": clause_node, "to_node": sibling_node, "rel": "HAS_SIBLING"})
                sib_count += 1
                if sib_count >= 2:  # cap at 2 siblings per seed to stay within token budget
                    break

    if s_targets:
        expanded = _fetch_clause_chunks(collection, s_targets, seen_chunk_ids, "HAS_SIBLING")
        result_chunks.extend(expanded)
        logger.debug("[graph_retriever] sibling expansion: +%d chunks", len(expanded))

    # ── 2. Citation expansion ─────────────────────────────────────────────────
    c_targets: list[tuple[str, str, str]] = []
    for spec_id, clause_id in seed_clause_keys:
        clause_node = f"clause:{spec_id}:{clause_id}"
        if not graph.has_node(clause_node):
            continue
        for _, neighbor, data in graph.out_edges(clause_node, data=True):
            if data.get("rel") == "CITES":
                nb_data = graph.nodes[neighbor]
                if nb_data.get("type") == "clause" and nb_data.get("clause_id"):
                    c_targets.append((nb_data["spec_id"], nb_data["clause_id"], "CITES"))
                    provenance.append({"from_node": clause_node, "to_node": neighbor, "rel": "CITES"})

    if c_targets:
        expanded = _fetch_clause_chunks(collection, c_targets, seen_chunk_ids, "CITES")
        result_chunks.extend(expanded)
        logger.debug("[graph_retriever] citation expansion: +%d chunks", len(expanded))

    # ── 3. Entity expansion ───────────────────────────────────────────────────
    from retrieval.classifier import extract_entities
    entities = extract_entities(question)
    e_targets: list[tuple[str, str, str]] = []

    if entities.get("api_name"):
        api_name = entities["api_name"]
        # Find api nodes whose api_name matches (substring, case-insensitive)
        for node, data in graph.nodes(data=True):
            if data.get("type") != "api":
                continue
            if api_name.lower() not in data.get("api_name", "").lower():
                continue
            # Follow HAS_ENDPOINT → DESCRIBED_IN → clause
            for _, ep_node, ep_data in graph.out_edges(node, data=True):
                if ep_data.get("rel") != "HAS_ENDPOINT":
                    continue
                for _, cl_node, cl_data in graph.out_edges(ep_node, data=True):
                    if cl_data.get("rel") != "DESCRIBED_IN":
                        continue
                    nb = graph.nodes[cl_node]
                    if nb.get("type") == "clause" and nb.get("clause_id"):
                        e_targets.append((nb["spec_id"], nb["clause_id"], "DESCRIBED_IN"))
                        provenance.append({"from_node": ep_node, "to_node": cl_node, "rel": "DESCRIBED_IN"})

    if entities.get("data_type"):
        dtype_name = entities["data_type"]
        for node, data in graph.nodes(data=True):
            if data.get("type") != "dtype":
                continue
            if dtype_name.lower() not in data.get("type_name", "").lower():
                continue
            spec_id = data.get("spec_id", "")
            type_name = data.get("type_name", "")
            if spec_id and type_name:
                # Try to find any clause in the same spec that might define it
                for spec_clause_node in graph.successors(f"spec:{spec_id}"):
                    cl = graph.nodes.get(spec_clause_node, {})
                    if cl.get("type") == "clause":
                        e_targets.append((spec_id, cl["clause_id"], "HAS_DATA_TYPE"))
                        provenance.append({"from_node": node, "to_node": spec_clause_node, "rel": "HAS_DATA_TYPE"})
                        break  # one clause hint per dtype is enough

    if e_targets:
        expanded = _fetch_clause_chunks(collection, e_targets, seen_chunk_ids, "entity")
        result_chunks.extend(expanded)
        logger.debug("[graph_retriever] entity expansion: +%d chunks", len(expanded))

    elapsed = time.perf_counter() - t0
    logger.info(
        "[graph_retriever] %s expand_with_graph: %d seeds → %d total chunks "
        "(%d provenance edges) in %.3fs",
        _ts(),
        len(seed_chunks),
        len(result_chunks),
        len(provenance),
        elapsed,
    )
    return result_chunks, provenance


# ── Internal helpers ──────────────────────────────────────────────────────────

def _fetch_clause_chunks(
    collection: "Collection",
    targets: list[tuple[str, str, str]],   # (spec_id, clause_id, rel)
    seen: set[str],
    default_rel: str,
) -> list[dict]:
    """Fetch chunks from ChromaDB for a list of (spec_id, clause_id) pairs.

    Deduplicates against `seen` (which is mutated in-place).
    Returned chunks carry graph_distance=1 and the given graph_rel.
    """
    results: list[dict] = []
    for spec_id, clause_id, rel in targets:
        if not spec_id or not clause_id:
            continue
        try:
            data = collection.get(
                where={"$and": [
                    {"spec_id":   {"$eq": spec_id}},
                    {"clause_id": {"$eq": clause_id}},
                ]},
                include=["documents", "metadatas"],
            )
        except Exception as exc:
            logger.debug("_fetch_clause_chunks: ChromaDB error for %s/%s: %s", spec_id, clause_id, exc)
            continue

        for chunk_id, doc, meta in zip(data["ids"], data["documents"] or [], data["metadatas"] or []):
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            results.append({
                "chunk_id":     chunk_id,
                "text":         doc,
                "score":        0.0,
                "spec_id":      meta.get("spec_id", spec_id),
                "release":      meta.get("release", ""),
                "clause_id":    meta.get("clause_id", clause_id),
                "clause_title": meta.get("clause_title", ""),
                "page":         meta.get("page", -1),
                "graph_distance": 1,
                "graph_rel":    rel or default_rel,
            })
    return results


def get_graph_seed_chunks(
    question: str,
    graph: nx.MultiDiGraph,
    collection: "Collection",
) -> list[dict]:
    """Phase 6: Directly resolve named entities in the question to clause chunks.

    Returns chunks that should be prepended before hybrid_search results
    when the question directly names a spec, clause, API, or data type.
    """
    t0 = time.perf_counter()
    from retrieval.classifier import extract_entities
    entities = extract_entities(question)
    targets: list[tuple[str, str, str]] = []

    # Named spec → collect first few clause nodes
    if entities.get("spec_id"):
        spec_node = f"spec:{entities['spec_id']}"
        if graph.has_node(spec_node):
            for _, clause_node, data in graph.out_edges(spec_node, data=True):
                if data.get("rel") == "CONTAINS":
                    nb = graph.nodes[clause_node]
                    if nb.get("type") == "clause":
                        targets.append((nb["spec_id"], nb["clause_id"], "spec_seed"))
                if len(targets) >= 3:
                    break

    # Named clause → direct lookup
    if entities.get("clause_id") and entities.get("spec_id"):
        targets.append((entities["spec_id"], entities["clause_id"], "clause_seed"))

    # Named API → follow DEFINES + HAS_ENDPOINT → DESCRIBED_IN
    if entities.get("api_name"):
        api_name = entities["api_name"]
        for node, data in graph.nodes(data=True):
            if data.get("type") != "api":
                continue
            if api_name.lower() not in data.get("api_name", "").lower():
                continue
            for _, ep_node, ep_data in graph.out_edges(node, data=True):
                if ep_data.get("rel") != "HAS_ENDPOINT":
                    continue
                for _, cl_node, cl_data in graph.out_edges(ep_node, data=True):
                    if cl_data.get("rel") == "DESCRIBED_IN":
                        nb = graph.nodes[cl_node]
                        if nb.get("type") == "clause":
                            targets.append((nb["spec_id"], nb["clause_id"], "api_seed"))
            if len(targets) >= 5:
                break

    if not targets:
        return []

    seen: set[str] = set()
    chunks = _fetch_clause_chunks(collection, targets, seen, "graph_seed")
    # Mark as seeds (distance=0) since we're pre-seeding before hybrid_search
    for c in chunks:
        c["graph_distance"] = 0
        c["graph_rel"] = "graph_seed"

    elapsed = time.perf_counter() - t0
    logger.info(
        "[graph_retriever] %s get_graph_seed_chunks: %d entity seeds → %d chunks in %.3fs",
        _ts(), len(targets), len(chunks), elapsed,
    )
    return chunks
