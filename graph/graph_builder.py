"""Incremental graph population helpers.

Called after each ingest to add new nodes/edges to the live graph
without triggering a full rebuild. All functions mutate the graph
in-place and update the module-level singleton via graph.store.set_graph.

Three builders, one per ingest path:
  add_clause_graph  — DOCX ingest → Spec/Clause nodes + CONTAINS/HAS_PARENT edges
  add_citation_graph — DOCX ingest → CITES edges from cross_refs
  add_entity_graph  — YAML ingest → Api/DataType/Endpoint/Attribute nodes + edges
"""
from __future__ import annotations

import logging
import time
from datetime import datetime
from typing import TYPE_CHECKING

import networkx as nx

if TYPE_CHECKING:
    from parsers.chunker import Clause
    from parsers.yaml_parser import ParsedYaml

logger = logging.getLogger(__name__)


def _ts() -> str:
    return datetime.now().strftime("%H:%M:%S.%f")[:-3]


def _wire_new_siblings(graph: nx.MultiDiGraph, new_nodes: list[str]) -> int:
    """For each newly added clause node, find existing siblings and add HAS_SIBLING edges.

    A sibling is any other clause that shares the same HAS_PARENT target.
    Returns the number of directed sibling edges added.
    """
    added = 0
    for node in new_nodes:
        # Find this node's parent
        parents = [
            v for _, v, d in graph.out_edges(node, data=True)
            if d.get("rel") == "HAS_PARENT"
        ]
        if not parents:
            continue
        parent_node = parents[0]
        # Find all other clauses that also point HAS_PARENT → same parent
        for candidate, _, d in graph.in_edges(parent_node, data=True):
            if d.get("rel") != "HAS_PARENT":
                continue
            if candidate == node:
                continue
            if graph.nodes.get(candidate, {}).get("type") != "clause":
                continue
            graph.add_edge(node,      candidate, rel="HAS_SIBLING")
            graph.add_edge(candidate, node,      rel="HAS_SIBLING")
            added += 2
    return added


def _infer_parent(clause_id: str) -> str | None:
    parts = clause_id.split(".")
    return ".".join(parts[:-1]) if len(parts) > 1 else None


# ── Phase 2a: Clause hierarchy ────────────────────────────────────────────────

def add_clause_graph(
    graph: nx.MultiDiGraph,
    spec_id: str,
    release: str,
    clauses: list["Clause"],
) -> int:
    """Add Spec and Clause nodes with CONTAINS + HAS_PARENT edges.

    Returns the number of new clause nodes added.
    Idempotent — re-adding an existing node is a no-op for NetworkX.
    """
    t0 = time.perf_counter()
    spec_node = f"spec:{spec_id}"
    if not graph.has_node(spec_node):
        graph.add_node(spec_node, type="spec", spec_id=spec_id, release=release)

    added = 0
    new_nodes: list[str] = []
    for clause in clauses:
        clause_node = f"clause:{spec_id}:{clause.clause_id}"
        if not graph.has_node(clause_node):
            graph.add_node(
                clause_node,
                type="clause",
                spec_id=spec_id,
                clause_id=clause.clause_id,
                clause_title=clause.clause_title,
                release=release,
            )
            added += 1
            new_nodes.append(clause_node)
        graph.add_edge(spec_node, clause_node, rel="CONTAINS")
        parent_id = clause.parent_id or _infer_parent(clause.clause_id)
        if parent_id:
            parent_node = f"clause:{spec_id}:{parent_id}"
            graph.add_edge(clause_node, parent_node, rel="HAS_PARENT")

    # Wire new nodes to their existing siblings
    sibling_edges = _wire_new_siblings(graph, new_nodes)

    elapsed = time.perf_counter() - t0
    logger.info(
        "[graph] %s add_clause_graph: spec=%s — +%d clause nodes, +%d sibling edges in %.3fs",
        _ts(), spec_id, added, sibling_edges, elapsed,
    )
    return added


# ── Phase 2b: Citation graph ──────────────────────────────────────────────────

def add_citation_graph(
    graph: nx.MultiDiGraph,
    cross_refs: list[dict],
) -> int:
    """Add CITES edges for a batch of cross-reference dicts.

    Dict keys match the raw output of parsers/docx_parser._extract_cross_refs:
      source_spec, source_clause, target_spec, target_clause, raw_text

    Returns the number of new CITES edges added.
    """
    t0 = time.perf_counter()
    added = 0
    for ref in cross_refs:
        src_spec   = ref.get("source_spec") or ref.get("source_spec_id") or ""
        src_clause = ref.get("source_clause") or ref.get("source_clause_id") or ""
        tgt_spec   = ref.get("target_spec") or ref.get("target_spec_id") or ""
        tgt_clause = ref.get("target_clause") or ref.get("target_clause_id") or ""
        snippet    = ref.get("raw_text") or ref.get("context_snippet") or ""

        if not src_spec or not tgt_spec:
            continue

        src_node = f"clause:{src_spec}:{src_clause}" if src_clause else f"spec:{src_spec}"
        tgt_node = f"clause:{tgt_spec}:{tgt_clause}" if tgt_clause else f"spec:{tgt_spec}"

        if not graph.has_node(src_node):
            graph.add_node(
                src_node,
                type="clause" if src_clause else "spec",
                spec_id=src_spec,
                clause_id=src_clause,
            )
        if not graph.has_node(tgt_node):
            graph.add_node(
                tgt_node,
                type="clause" if tgt_clause else "spec",
                spec_id=tgt_spec,
                clause_id=tgt_clause,
            )

        graph.add_edge(src_node, tgt_node, rel="CITES", context_snippet=snippet)
        added += 1

    elapsed = time.perf_counter() - t0
    logger.info(
        "[graph] %s add_citation_graph: +%d CITES edges in %.3fs",
        _ts(), added, elapsed,
    )
    return added


# ── Phase 3: Entity graph ─────────────────────────────────────────────────────

def add_entity_graph(
    graph: nx.MultiDiGraph,
    parsed_yaml: "ParsedYaml",
    spec_id: str,
    release: str,
) -> dict[str, int]:
    """Add Api, DataType, Endpoint, and cross-spec Attribute nodes.

    Returns counts: {"apis": n, "data_types": n, "endpoints": n, "attributes": n}
    """
    t0 = time.perf_counter()
    counts = {"apis": 0, "data_types": 0, "endpoints": 0, "attributes": 0}

    spec_node = f"spec:{spec_id}"
    if not graph.has_node(spec_node):
        graph.add_node(spec_node, type="spec", spec_id=spec_id, release=release)

    # Api node
    api_node = f"api:{spec_id}:{parsed_yaml.api_name}"
    if not graph.has_node(api_node):
        graph.add_node(
            api_node,
            type="api",
            spec_id=spec_id,
            release=release,
            api_name=parsed_yaml.api_name,
            version=parsed_yaml.version or "",
            base_path=parsed_yaml.base_path or "",
        )
        counts["apis"] += 1
    graph.add_edge(spec_node, api_node, rel="DEFINES")

    dtype_nodes: dict[str, str] = {}  # type_name → node_id

    # DataType nodes
    for dt in parsed_yaml.data_types:
        dt_node = f"dtype:{dt.spec_id}:{dt.type_name}"
        if not graph.has_node(dt_node):
            graph.add_node(
                dt_node,
                type="dtype",
                spec_id=dt.spec_id,
                release=dt.release,
                type_name=dt.type_name,
            )
            counts["data_types"] += 1
        graph.add_edge(api_node, dt_node, rel="HAS_DATA_TYPE")
        dtype_nodes[dt.type_name] = dt_node

        # Cross-spec attribute edges
        for attr in dt.attributes:
            if not attr.ref_spec or not attr.ref_type:
                continue
            tgt_node = f"dtype:{attr.ref_spec}:{attr.ref_type}"
            if not graph.has_node(tgt_node):
                graph.add_node(
                    tgt_node,
                    type="dtype",
                    spec_id=attr.ref_spec,
                    type_name=attr.ref_type,
                )
            graph.add_edge(
                dt_node,
                tgt_node,
                rel="HAS_ATTRIBUTE",
                field_name=attr.field_name,
                mandatory=attr.is_mandatory,
            )
            counts["attributes"] += 1

    # Endpoint nodes
    for ep in parsed_yaml.endpoints:
        op_id   = ep.operation_id or f"{ep.method}:{ep.path}"
        ep_node = f"endpoint:{spec_id}:{op_id}"
        if not graph.has_node(ep_node):
            graph.add_node(
                ep_node,
                type="endpoint",
                spec_id=spec_id,
                path=ep.path,
                method=ep.method,
                operation_id=op_id,
                summary=ep.summary or "",
            )
            counts["endpoints"] += 1
        graph.add_edge(api_node, ep_node, rel="HAS_ENDPOINT")
        if ep.clause_ref:
            clause_node = f"clause:{spec_id}:{ep.clause_ref}"
            if graph.has_node(clause_node):
                graph.add_edge(ep_node, clause_node, rel="DESCRIBED_IN")

    elapsed = time.perf_counter() - t0
    logger.info(
        "[graph] %s add_entity_graph: api=%s — +%d apis, +%d dtypes, +%d endpoints, "
        "+%d attr-edges in %.3fs",
        _ts(), parsed_yaml.api_name,
        counts["apis"], counts["data_types"], counts["endpoints"], counts["attributes"],
        elapsed,
    )
    return counts
