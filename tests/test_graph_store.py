"""Tests for graph/store.py — build_graph() and singleton behaviour."""
import networkx as nx
import pytest

from graph.store import build_graph, get_graph, set_graph


# ── build_graph ───────────────────────────────────────────────────────────────

def test_build_graph_empty_inputs():
    G = build_graph([], [], [], [], [], [])
    assert isinstance(G, nx.MultiDiGraph)
    assert G.number_of_nodes() == 0


def test_build_graph_creates_spec_and_clause_nodes():
    meta = [
        {"spec_id": "29.503", "clause_id": "4.2.1", "clause_title": "Registration", "release": "Rel-19"},
        {"spec_id": "29.503", "clause_id": "4.2",   "clause_title": "UE Context",   "release": "Rel-19"},
    ]
    G = build_graph(meta, [], [], [], [], [])
    assert G.has_node("spec:29.503")
    assert G.has_node("clause:29.503:4.2.1")
    assert G.has_node("clause:29.503:4.2")


def test_build_graph_contains_edges():
    meta = [{"spec_id": "29.503", "clause_id": "4.2.1", "clause_title": "Reg", "release": "Rel-19"}]
    G = build_graph(meta, [], [], [], [], [])
    edges = [(u, v, d["rel"]) for u, v, d in G.edges(data=True)]
    assert ("spec:29.503", "clause:29.503:4.2.1", "CONTAINS") in edges


def test_build_graph_has_parent_edge():
    meta = [{"spec_id": "29.503", "clause_id": "4.2.1", "clause_title": "Reg", "release": "Rel-19"}]
    G = build_graph(meta, [], [], [], [], [])
    # 4.2.1 → HAS_PARENT → 4.2 (stub node inferred)
    parent_edges = [
        (u, v, d["rel"])
        for u, v, d in G.edges(data=True)
        if d.get("rel") == "HAS_PARENT"
    ]
    assert len(parent_edges) == 1
    assert parent_edges[0][0] == "clause:29.503:4.2.1"
    assert parent_edges[0][1] == "clause:29.503:4.2"


def test_build_graph_cites_edges():
    meta = [
        {"spec_id": "29.503", "clause_id": "4.2.1", "clause_title": "Reg",      "release": "Rel-19"},
        {"spec_id": "29.502", "clause_id": "5",     "clause_title": "Svc Ops",  "release": "Rel-19"},
    ]
    refs = [
        {
            "source_spec_id":   "29.503",
            "source_clause_id": "4.2.1",
            "target_spec_id":   "29.502",
            "target_clause_id": "5",
            "context_snippet":  "see TS 29.502 clause 5",
        }
    ]
    G = build_graph(meta, refs, [], [], [], [])
    cites_edges = [(u, v) for u, v, d in G.edges(data=True) if d.get("rel") == "CITES"]
    assert ("clause:29.503:4.2.1", "clause:29.502:5") in cites_edges


def test_build_graph_entity_nodes():
    apis = [{"id": 1, "spec_id": "29.503", "release": "Rel-19",
             "api_name": "Nudm_UECM", "api_version": "1.0", "base_path": "/nudm"}]
    dts  = [{"id": 10, "api_id": 1, "spec_id": "29.503", "release": "Rel-19",
             "type_name": "UeContextId"}]
    eps  = [{"id": 20, "api_id": 1, "spec_id": "29.503", "path": "/ue-contexts/{ueId}",
             "method": "PUT", "operation_id": "RegisterUeContext",
             "summary": "Register", "clause_ref": None}]
    G = build_graph([], [], apis, dts, eps, [])
    assert G.has_node("api:29.503:Nudm_UECM")
    assert G.has_node("dtype:29.503:UeContextId")
    assert G.has_node("endpoint:29.503:RegisterUeContext")


def test_build_graph_attribute_cross_spec_edge():
    apis  = [{"id": 1, "spec_id": "29.503", "release": "Rel-19",
              "api_name": "Nudm_UECM", "api_version": None, "base_path": None}]
    dts   = [{"id": 10, "api_id": 1, "spec_id": "29.503", "release": "Rel-19",
              "type_name": "UeContextId"}]
    attrs = [{"data_type_id": 10, "field_name": "supi", "is_mandatory": True,
              "ref_spec": "29.571", "ref_type": "Supi"}]
    G = build_graph([], [], apis, dts, [], attrs)
    assert G.has_node("dtype:29.503:UeContextId")
    assert G.has_node("dtype:29.571:Supi")
    attr_edges = [(u, v, d["rel"]) for u, v, d in G.edges(data=True) if d.get("rel") == "HAS_ATTRIBUTE"]
    assert ("dtype:29.503:UeContextId", "dtype:29.571:Supi", "HAS_ATTRIBUTE") in attr_edges


# ── Singleton ─────────────────────────────────────────────────────────────────

def test_build_graph_sibling_edges_created():
    # Two clauses with the same parent should get HAS_SIBLING edges
    meta = [
        {"spec_id": "29.503", "clause_id": "4.2.1", "clause_title": "Reg",   "release": "Rel-19"},
        {"spec_id": "29.503", "clause_id": "4.2.2", "clause_title": "Dereg", "release": "Rel-19"},
    ]
    G = build_graph(meta, [], [], [], [], [])
    sibling_edges = [(u, v) for u, v, d in G.edges(data=True) if d.get("rel") == "HAS_SIBLING"]
    assert ("clause:29.503:4.2.1", "clause:29.503:4.2.2") in sibling_edges
    assert ("clause:29.503:4.2.2", "clause:29.503:4.2.1") in sibling_edges


def test_build_graph_no_sibling_for_only_child():
    meta = [{"spec_id": "29.503", "clause_id": "4.2.1", "clause_title": "Reg", "release": "Rel-19"}]
    G = build_graph(meta, [], [], [], [], [])
    sibling_edges = [d for *_, d in G.edges(data=True) if d.get("rel") == "HAS_SIBLING"]
    assert len(sibling_edges) == 0


def test_build_graph_siblings_only_within_same_parent():
    # 4.2.1 and 4.2.2 share parent 4.2; 4.3.1 has parent 4.3 — no cross-parent siblings
    meta = [
        {"spec_id": "29.503", "clause_id": "4.2.1", "clause_title": "A", "release": "Rel-19"},
        {"spec_id": "29.503", "clause_id": "4.2.2", "clause_title": "B", "release": "Rel-19"},
        {"spec_id": "29.503", "clause_id": "4.3.1", "clause_title": "C", "release": "Rel-19"},
    ]
    G = build_graph(meta, [], [], [], [], [])
    sibling_edges = {(u, v) for u, v, d in G.edges(data=True) if d.get("rel") == "HAS_SIBLING"}
    # 4.2.1 ↔ 4.2.2 should exist
    assert ("clause:29.503:4.2.1", "clause:29.503:4.2.2") in sibling_edges
    # 4.2.1 ↔ 4.3.1 should NOT exist (different parents)
    assert ("clause:29.503:4.2.1", "clause:29.503:4.3.1") not in sibling_edges


def test_get_graph_raises_before_build():
    # Temporarily unset the singleton
    from graph import store as s
    original = s._graph
    s._graph = None
    with pytest.raises(RuntimeError, match="not initialised"):
        get_graph()
    s._graph = original  # restore


def test_set_graph_and_get_graph():
    G = nx.MultiDiGraph()
    G.add_node("spec:test")
    set_graph(G)
    assert get_graph().has_node("spec:test")
