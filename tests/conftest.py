"""Shared fixtures for Graph RAG tests.

All fixtures are in-memory and require no DB, ChromaDB, or Ollama.
"""
from __future__ import annotations

import networkx as nx
import pytest


# ── Minimal graph fixture ─────────────────────────────────────────────────────

@pytest.fixture
def small_graph() -> nx.MultiDiGraph:
    """A small pre-built graph covering two specs with known structure."""
    G = nx.MultiDiGraph()

    # Spec nodes
    G.add_node("spec:29.503", type="spec", spec_id="29.503", release="Rel-19")
    G.add_node("spec:29.502", type="spec", spec_id="29.502", release="Rel-19")

    # Clause nodes for 29.503
    for cid, title in [
        ("4",     "General"),
        ("4.2",   "UE Context Management"),
        ("4.2.1", "Registration"),
        ("4.2.2", "Deregistration"),
    ]:
        G.add_node(f"clause:29.503:{cid}", type="clause", spec_id="29.503",
                   clause_id=cid, clause_title=title, release="Rel-19")
        G.add_edge("spec:29.503", f"clause:29.503:{cid}", rel="CONTAINS")

    # Hierarchy edges (HAS_PARENT)
    G.add_edge("clause:29.503:4.2",   "clause:29.503:4",   rel="HAS_PARENT")
    G.add_edge("clause:29.503:4.2.1", "clause:29.503:4.2", rel="HAS_PARENT")
    G.add_edge("clause:29.503:4.2.2", "clause:29.503:4.2", rel="HAS_PARENT")

    # Clause nodes for 29.502
    G.add_node("clause:29.502:5", type="clause", spec_id="29.502",
               clause_id="5", clause_title="Service Operations", release="Rel-19")
    G.add_edge("spec:29.502", "clause:29.502:5", rel="CONTAINS")

    # Citation edge: 29.503 §4.2.1 cites 29.502 §5
    G.add_edge(
        "clause:29.503:4.2.1",
        "clause:29.502:5",
        rel="CITES",
        context_snippet="as specified in TS 29.502 clause 5",
    )

    # Api + Endpoint + DataType nodes for 29.503
    G.add_node("api:29.503:Nudm_UECM", type="api", spec_id="29.503",
               release="Rel-19", api_name="Nudm_UECM", version="1.0", base_path="/nudm-uecm/v1")
    G.add_edge("spec:29.503", "api:29.503:Nudm_UECM", rel="DEFINES")

    G.add_node("endpoint:29.503:RegisterUeContext", type="endpoint", spec_id="29.503",
               path="/ue-contexts/{ueId}", method="PUT",
               operation_id="RegisterUeContext", summary="Register UE context")
    G.add_edge("api:29.503:Nudm_UECM", "endpoint:29.503:RegisterUeContext", rel="HAS_ENDPOINT")
    G.add_edge("endpoint:29.503:RegisterUeContext", "clause:29.503:4.2.1", rel="DESCRIBED_IN")

    G.add_node("dtype:29.503:UeContextId", type="dtype", spec_id="29.503",
               release="Rel-19", type_name="UeContextId")
    G.add_edge("api:29.503:Nudm_UECM", "dtype:29.503:UeContextId", rel="HAS_DATA_TYPE")

    return G


# ── Seed chunk fixtures ───────────────────────────────────────────────────────

@pytest.fixture
def seed_chunks_4_2_1() -> list[dict]:
    return [
        {
            "chunk_id":    "29.503_4.2.1_0",
            "text":        "The UE registration procedure is defined here.",
            "score":       0.9,
            "spec_id":     "29.503",
            "release":     "Rel-19",
            "clause_id":   "4.2.1",
            "clause_title": "Registration",
            "page":        -1,
        }
    ]


@pytest.fixture
def seed_chunks_4_2_2() -> list[dict]:
    return [
        {
            "chunk_id":    "29.503_4.2.2_0",
            "text":        "Deregistration clears the UE context.",
            "score":       0.85,
            "spec_id":     "29.503",
            "release":     "Rel-19",
            "clause_id":   "4.2.2",
            "clause_title": "Deregistration",
            "page":        -1,
        }
    ]
