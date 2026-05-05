"""NetworkX-based in-memory knowledge graph singleton.

The graph is a MultiDiGraph rebuilt from ChromaDB metadata + PostgreSQL
at app startup, and updated incrementally after each ingest.
It is NOT persisted to disk — restart triggers a full rebuild.

Node ID conventions:
  "spec:{spec_id}"                    e.g. "spec:29.503"
  "clause:{spec_id}:{clause_id}"      e.g. "clause:29.503:4.2.1"
  "api:{spec_id}:{api_name}"          e.g. "api:29.503:Nudm_UECM"
  "dtype:{spec_id}:{type_name}"       e.g. "dtype:29.503:UeContextId"
  "endpoint:{spec_id}:{operation_id}" e.g. "endpoint:29.503:RegisterUeContext"

Edge attribute "rel" holds the relationship type:
  CONTAINS, HAS_PARENT, CITES, DEFINES,
  HAS_ENDPOINT, HAS_DATA_TYPE, HAS_ATTRIBUTE, DESCRIBED_IN
"""
from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING

import networkx as nx

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

logger = logging.getLogger(__name__)

_graph: nx.MultiDiGraph | None = None


# ── Public accessors ──────────────────────────────────────────────────────────

def get_graph() -> nx.MultiDiGraph:
    """Return the live graph. Raises RuntimeError if not yet built."""
    if _graph is None:
        raise RuntimeError(
            "Graph not initialised — call rebuild_from_db() during app startup"
        )
    return _graph


def set_graph(g: nx.MultiDiGraph) -> None:
    """Replace the module-level graph (used by graph_builder after ingest)."""
    global _graph
    _graph = g


# ── Core builder ─────────────────────────────────────────────────────────────

def build_graph(
    chroma_meta: list[dict],
    cross_refs:  list[dict],
    apis:        list[dict],
    data_types:  list[dict],
    endpoints:   list[dict],
    attributes:  list[dict],
) -> nx.MultiDiGraph:
    """Build a fresh MultiDiGraph from raw data rows.

    All parameters accept plain dicts — no ORM objects here so this
    function can be called from tests without a database.

    Timing logged at INFO level with elapsed seconds.
    """
    t0 = time.perf_counter()
    G: nx.MultiDiGraph = nx.MultiDiGraph()

    # ── Spec + Clause nodes from ChromaDB metadata ────────────────────────
    seen_specs: set[str] = set()
    for row in chroma_meta:
        spec_id   = row.get("spec_id", "")
        clause_id = row.get("clause_id", "")
        release   = row.get("release", "")
        title     = row.get("clause_title", "")
        if not spec_id or not clause_id:
            continue

        spec_node   = f"spec:{spec_id}"
        clause_node = f"clause:{spec_id}:{clause_id}"

        if spec_node not in seen_specs:
            G.add_node(spec_node, type="spec", spec_id=spec_id, release=release)
            seen_specs.add(spec_node)

        G.add_node(
            clause_node,
            type="clause",
            spec_id=spec_id,
            clause_id=clause_id,
            clause_title=title,
            release=release,
        )
        G.add_edge(spec_node, clause_node, rel="CONTAINS")

        parent_id = _infer_parent(clause_id)
        if parent_id:
            parent_node = f"clause:{spec_id}:{parent_id}"
            G.add_edge(clause_node, parent_node, rel="HAS_PARENT")

    # ── HAS_SIBLING edges ─────────────────────────────────────────────────
    sibling_count = _add_sibling_edges(G)

    t1 = time.perf_counter()
    logger.info(
        "[graph] clause nodes: %d specs, %d clauses, %d sibling edges in %.3fs",
        sum(1 for n, d in G.nodes(data=True) if d.get("type") == "spec"),
        sum(1 for n, d in G.nodes(data=True) if d.get("type") == "clause"),
        sibling_count,
        t1 - t0,
    )

    # ── CITES edges from cross_refs ───────────────────────────────────────
    for ref in cross_refs:
        src_spec   = ref.get("source_spec_id", "")
        src_clause = ref.get("source_clause_id") or ""
        tgt_spec   = ref.get("target_spec_id", "")
        tgt_clause = ref.get("target_clause_id") or ""
        snippet    = ref.get("context_snippet") or ""
        if not src_spec or not tgt_spec:
            continue

        src_node = f"clause:{src_spec}:{src_clause}" if src_clause else f"spec:{src_spec}"
        tgt_node = f"clause:{tgt_spec}:{tgt_clause}" if tgt_clause else f"spec:{tgt_spec}"

        if src_node not in G:
            G.add_node(
                src_node,
                type="clause" if src_clause else "spec",
                spec_id=src_spec,
                clause_id=src_clause,
            )
        if tgt_node not in G:
            G.add_node(
                tgt_node,
                type="clause" if tgt_clause else "spec",
                spec_id=tgt_spec,
                clause_id=tgt_clause,
            )
        G.add_edge(src_node, tgt_node, rel="CITES", context_snippet=snippet)

    t2 = time.perf_counter()
    logger.info(
        "[graph] citation edges: %d CITES edges in %.3fs",
        sum(1 for *_, d in G.edges(data=True) if d.get("rel") == "CITES"),
        t2 - t1,
    )

    # ── Entity nodes (Api, DataType, Endpoint, Attribute) ─────────────────
    api_id_map:   dict[int, str] = {}
    dtype_id_map: dict[int, str] = {}

    for api in apis:
        node_id = f"api:{api['spec_id']}:{api['api_name']}"
        G.add_node(
            node_id,
            type="api",
            spec_id=api["spec_id"],
            release=api["release"],
            api_name=api["api_name"],
            version=api.get("api_version") or "",
            base_path=api.get("base_path") or "",
        )
        spec_node = f"spec:{api['spec_id']}"
        if spec_node not in G:
            G.add_node(spec_node, type="spec", spec_id=api["spec_id"], release=api["release"])
        G.add_edge(spec_node, node_id, rel="DEFINES")
        api_id_map[api["id"]] = node_id

    for dt in data_types:
        node_id = f"dtype:{dt['spec_id']}:{dt['type_name']}"
        G.add_node(
            node_id,
            type="dtype",
            spec_id=dt["spec_id"],
            release=dt["release"],
            type_name=dt["type_name"],
        )
        api_node = api_id_map.get(dt["api_id"])
        if api_node:
            G.add_edge(api_node, node_id, rel="HAS_DATA_TYPE")
        dtype_id_map[dt["id"]] = node_id

    for ep in endpoints:
        op_id   = ep.get("operation_id") or f"{ep['method']}:{ep['path']}"
        node_id = f"endpoint:{ep['spec_id']}:{op_id}"
        G.add_node(
            node_id,
            type="endpoint",
            spec_id=ep["spec_id"],
            path=ep["path"],
            method=ep["method"],
            operation_id=op_id,
            summary=ep.get("summary") or "",
        )
        api_node = api_id_map.get(ep["api_id"])
        if api_node:
            G.add_edge(api_node, node_id, rel="HAS_ENDPOINT")
        if ep.get("clause_ref") and ep.get("spec_id"):
            clause_node = f"clause:{ep['spec_id']}:{ep['clause_ref']}"
            if clause_node in G:
                G.add_edge(node_id, clause_node, rel="DESCRIBED_IN")

    for attr in attributes:
        if not attr.get("ref_spec") or not attr.get("ref_type"):
            continue
        src_node = dtype_id_map.get(attr["data_type_id"])
        tgt_node = f"dtype:{attr['ref_spec']}:{attr['ref_type']}"
        if src_node and src_node in G:
            if tgt_node not in G:
                G.add_node(
                    tgt_node,
                    type="dtype",
                    spec_id=attr["ref_spec"],
                    type_name=attr["ref_type"],
                )
            G.add_edge(
                src_node,
                tgt_node,
                rel="HAS_ATTRIBUTE",
                field_name=attr.get("field_name") or "",
                mandatory=attr.get("is_mandatory", False),
            )

    elapsed = time.perf_counter() - t0
    logger.info(
        "[graph] build_graph complete: %d nodes, %d edges in %.3fs",
        G.number_of_nodes(),
        G.number_of_edges(),
        elapsed,
    )
    return G


# ── DB-backed rebuild ─────────────────────────────────────────────────────────

async def rebuild_from_db(session: "AsyncSession") -> nx.MultiDiGraph:
    """Rebuild the in-memory graph from PostgreSQL + ChromaDB.

    Safe to call at startup even if the DB is empty or unreachable —
    returns an empty graph and logs a warning in that case.
    """
    global _graph

    t0 = time.perf_counter()
    logger.info("[graph] rebuild_from_db: started at %s", _now())

    try:
        from sqlalchemy import select
        from db.models import Api, Attribute, DataType, Endpoint, CrossRef
        from retrieval.vector_store import get_all_chroma_meta

        chroma_meta = get_all_chroma_meta()
        logger.info("[graph] rebuild_from_db: %d ChromaDB metadata rows", len(chroma_meta))

        apis_rows = (await session.execute(select(Api))).scalars().all()
        dt_rows   = (await session.execute(select(DataType))).scalars().all()
        ref_rows  = (await session.execute(select(CrossRef))).scalars().all()
        attr_rows = (await session.execute(select(Attribute))).scalars().all()

        # Endpoint needs spec_id via Api join
        from sqlalchemy.orm import selectinload
        ep_stmt = select(Endpoint, Api.spec_id).join(Api, Endpoint.api_id == Api.id)
        ep_rows = (await session.execute(ep_stmt)).all()

        # Build api_id → spec_id map for endpoint dicts
        api_spec_map = {a.id: a.spec_id for a in apis_rows}

        _graph = build_graph(
            chroma_meta=chroma_meta,
            cross_refs=[
                {
                    "source_spec_id":   r.source_spec_id,
                    "source_clause_id": r.source_clause_id,
                    "target_spec_id":   r.target_spec_id,
                    "target_clause_id": r.target_clause_id,
                    "context_snippet":  r.context_snippet,
                }
                for r in ref_rows
            ],
            apis=[
                {
                    "id":          a.id,
                    "spec_id":     a.spec_id,
                    "release":     a.release,
                    "api_name":    a.api_name,
                    "api_version": a.api_version,
                    "base_path":   a.base_path,
                }
                for a in apis_rows
            ],
            data_types=[
                {
                    "id":       d.id,
                    "api_id":   d.api_id,
                    "spec_id":  d.spec_id,
                    "release":  d.release,
                    "type_name": d.type_name,
                }
                for d in dt_rows
            ],
            endpoints=[
                {
                    "id":           ep.id,
                    "api_id":       ep.api_id,
                    "spec_id":      spec_id,
                    "path":         ep.path,
                    "method":       ep.method,
                    "operation_id": ep.operation_id,
                    "summary":      ep.summary,
                    "clause_ref":   ep.clause_ref,
                }
                for ep, spec_id in ep_rows
            ],
            attributes=[
                {
                    "data_type_id": a.data_type_id,
                    "field_name":   a.field_name,
                    "is_mandatory": a.is_mandatory,
                    "ref_spec":     a.ref_spec,
                    "ref_type":     a.ref_type,
                }
                for a in attr_rows
            ],
        )

    except Exception as exc:
        logger.warning(
            "[graph] rebuild_from_db: failed (%.3fs elapsed) — %s. "
            "Graph RAG features will be unavailable until next successful rebuild.",
            time.perf_counter() - t0,
            exc,
        )
        _graph = nx.MultiDiGraph()

    elapsed = time.perf_counter() - t0
    logger.info(
        "[graph] rebuild_from_db: finished at %s — %d nodes, %d edges, total %.3fs",
        _now(),
        _graph.number_of_nodes(),
        _graph.number_of_edges(),
        elapsed,
    )
    return _graph


# ── Helpers ───────────────────────────────────────────────────────────────────

def _add_sibling_edges(G: nx.MultiDiGraph) -> int:
    """Group clause nodes by their parent and add bidirectional HAS_SIBLING edges.

    Returns the number of directed sibling edges added.
    Called once inside build_graph() after all HAS_PARENT edges exist.
    """
    # Build parent_node → [child_nodes] map
    parent_to_children: dict[str, list[str]] = {}
    for node, data in G.nodes(data=True):
        if data.get("type") != "clause":
            continue
        for _, parent_node, edge_data in G.out_edges(node, data=True):
            if edge_data.get("rel") == "HAS_PARENT":
                parent_to_children.setdefault(parent_node, []).append(node)

    added = 0
    for children in parent_to_children.values():
        if len(children) < 2:
            continue
        for i, child_a in enumerate(children):
            for child_b in children[i + 1:]:
                G.add_edge(child_a, child_b, rel="HAS_SIBLING")
                G.add_edge(child_b, child_a, rel="HAS_SIBLING")
                added += 2
    return added


def _infer_parent(clause_id: str) -> str | None:
    parts = clause_id.split(".")
    return ".".join(parts[:-1]) if len(parts) > 1 else None


def _now() -> str:
    from datetime import datetime
    return datetime.now().strftime("%H:%M:%S.%f")[:-3]
